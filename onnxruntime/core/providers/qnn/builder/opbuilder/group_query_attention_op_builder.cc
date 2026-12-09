// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <iterator>
#include <numeric>
#include <optional>
#include <vector>

#include "QnnOpDef.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

#ifdef QNN_GROUP_QUERY_ATTENTION_AVAILABLE
// shortcut: engineering backend tensor type 14, replace with the SDK enum when published.
constexpr Qnn_TensorType_t kPersistentTensorType = static_cast<Qnn_TensorType_t>(14);

static Ort::Status GetGqaCacheCapacity(QnnModelWrapper& qnn_model_wrapper,
                                       const OrtNodeUnit& node_unit,
                                       uint32_t& cache_capacity) {
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() > 1 && outputs[1].Exists(), "Required output tensor present_key not provided");
  TensorInfo present_key_tensor_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[1], present_key_tensor_info));
  RETURN_IF_NOT(present_key_tensor_info.shape.size() == 4, "Unexpected rank for present_key");
  cache_capacity = present_key_tensor_info.shape[2];
  return Ort::Status();
}

// A window covering the entire cache adds no attention restriction when eviction is disabled.
static int32_t NormalizeLocalWindowSize(int32_t local_window_size,
                                        int32_t sliding_window_cache,
                                        uint32_t cache_capacity) {
  if (sliding_window_cache == 0 && local_window_size >= 0 &&
      static_cast<uint32_t>(local_window_size) >= cache_capacity) {
    return -1;
  }
  return local_window_size;
}

class GroupQueryAttentionOpBuilder : public BaseOpBuilder {
 public:
  GroupQueryAttentionOpBuilder() : BaseOpBuilder("GroupQueryAttentionOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(GroupQueryAttentionOpBuilder);

 protected:
  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override ORT_MUST_USE_RESULT;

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

Ort::Status GroupQueryAttentionOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        const Ort::Logger& logger) const {
  auto backend_type = qnn_model_wrapper.GetQnnBackendType();

  RETURN_IF_NOT(IsGpuBackend(backend_type) || backend_type == QnnBackendType::HTP,
                "GroupQueryAttention is only supported with the GPU and HTP backends");

  const size_t num_inputs = node_unit.Inputs().size();
  const auto& inputs = node_unit.Inputs();

  const size_t num_outputs = node_unit.Outputs().size();
  const auto& outputs = node_unit.Outputs();

  if (qnn_model_wrapper.GetModelSettings().enable_htp_persistent_buffer) {
    RETURN_IF_NOT(backend_type == QnnBackendType::HTP, "Persistent GQA buffers require the HTP backend");
    const bool has_past_key = num_inputs > 3 && inputs[3].Exists();
    const bool has_past_value = num_inputs > 4 && inputs[4].Exists();
    RETURN_IF_NOT(has_past_key == has_past_value, "Persistent GQA requires both past KV inputs or neither");
    if (has_past_key) {
      RETURN_IF_NOT(qnn_model_wrapper.IsGraphInput(inputs[3].name) &&
                        qnn_model_wrapper.IsGraphInput(inputs[4].name),
                    "Persistent GQA past KV tensors must be graph inputs");
    }
    RETURN_IF_NOT(num_outputs >= 3 && outputs[1].Exists() && outputs[2].Exists(),
                  "Persistent GQA requires present_key and present_value outputs with shape information");
  }

  uint32_t cache_capacity = 0;
  RETURN_IF_ERROR(GetGqaCacheCapacity(qnn_model_wrapper, node_unit, cache_capacity));

  const size_t max_num_outputs = 4;

#ifndef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
  const bool has_attention_bias = num_inputs > 10 && inputs[10].Exists();
  RETURN_IF(has_attention_bias,
            "attention_bias requires QNN EP built with QAIRT SDK >= 2.53 (QNN API >= 2.42)");
#endif  // !QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE

  // head_sink (input 11) is supported by QNN GroupQueryAttention on GPU only.
  const bool has_head_sink = num_inputs > 11 && inputs[11].Exists();
  RETURN_IF(has_head_sink && !IsGpuBackend(backend_type),
            "head_sink is only supported by QNN GroupQueryAttention on GPU");
#ifndef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
  RETURN_IF(has_head_sink,
            "head_sink requires QNN EP built with QAIRT SDK >= 2.53 (QNN API >= 2.42)");
#endif  // !QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE

  // Reject unsupported inputs when present, allowing empty trailing optional slots as the schema evolves.
  for (size_t i = 12; i < num_inputs; ++i) {
    RETURN_IF(inputs[i].Exists(),
              ("Unsupported optional GroupQueryAttention input: " + inputs[i].name).c_str());
  }

  RETURN_IF(num_outputs > 3 && outputs[3].Exists(), "output_qk output is not supported");
  RETURN_IF(num_outputs > max_num_outputs,
            ("More than " + std::to_string(max_num_outputs) + " outputs provided, which is unsupported").c_str());

  OrtNodeAttrHelper node_helper(node_unit);

  RETURN_IF_NOT(node_helper.HasAttr("num_heads"), "required attribute num_heads not provided");
  RETURN_IF_NOT(node_helper.HasAttr("kv_num_heads"), "required attribute kv_num_heads not provided");

  std::string k_quant_type = node_helper.Get("k_quant_type", std::string("NONE"));
  RETURN_IF(k_quant_type != "NONE", "k_quant_type != NONE not supported");
  std::string v_quant_type = node_helper.Get("v_quant_type", std::string("NONE"));
  RETURN_IF(v_quant_type != "NONE", "v_quant_type != NONE not supported");
  RETURN_IF(node_helper.HasAttr("kv_cache_bit_width"),
            "kv_cache_bit_width attribute not supported");

  int32_t causal = node_helper.Get("causal", 1);
  RETURN_IF(causal != 1, "causal != 1 not supported");

  int32_t sliding_window_cache = node_helper.Get("sliding_window_cache", 0);
  RETURN_IF(sliding_window_cache != 0 && sliding_window_cache != 1,
            "sliding_window_cache must be 0 or 1");

  int32_t local_window_size = node_helper.Get("local_window_size", -1);
  RETURN_IF(local_window_size < -1 || local_window_size == 0,
            ("unsupported value for local_window_size: " + std::to_string(local_window_size)).c_str());
  RETURN_IF(sliding_window_cache == 1 && local_window_size <= 0,
            "sliding_window_cache requires local_window_size > 0");
#ifndef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
  const int32_t qnn_local_window_size =
      NormalizeLocalWindowSize(local_window_size, sliding_window_cache, cache_capacity);
  const bool uses_window_features = sliding_window_cache != 0 || qnn_local_window_size != -1;
  RETURN_IF(uses_window_features,
            "Truncating local windows and sliding_window_cache require QNN EP built with "
            "QAIRT SDK >= 2.53 (QNN API >= 2.42)");
#endif  // !QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE

  int32_t qk_output = node_helper.Get("qk_output", 0);
  RETURN_IF(qk_output != 0, "qk_output != 0 not supported");

  // note: QNN RotaryEmbedding supports the interleaved attribute, but QNN GroupQueryAttention does not.
  //       We could support ONNX GQA w/ rotary_interleaved by decomposing it into QNN RotaryEmbeddings (w/ interleaved)
  //       + QNN GQA.
  int32_t rotary_interleaved = node_helper.Get("rotary_interleaved", 0);
  RETURN_IF(rotary_interleaved != 0, "rotary_interleaved != 0 not supported");

  int32_t smooth_softmax = node_helper.Get("smooth_softmax", -1);
  RETURN_IF(smooth_softmax != -1, "smooth_softmax != -1 not supported");

  float softcap = node_helper.Get("softcap", 0.0f);
  RETURN_IF(softcap != 0.0f, "softcap != 0 not supported");

  return AddToModelBuilder(qnn_model_wrapper, node_unit, logger, /*do_op_validation=*/true);
}

Ort::Status GroupQueryAttentionOpBuilder::ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        const Ort::Logger& logger,
                                                        std::vector<std::string>& input_names,
                                                        bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(do_op_validation);
  const auto& onnx_inputs = node_unit.Inputs();

  constexpr std::optional<size_t> qnn_idx_to_onnx[]{
      0u,  // query
      5u,  // seqlens_K
      6u,  // total_sequence_length
      1u,  // key
      2u,  // value
      3u,  // past_key
      4u,  // past_value
      7u,  // cos_cache
      8u,  // sin_cache
      9u,  // position_ids (cast to INT32 by the base pipeline)
#ifdef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
      // HTP consumes all 14 extended inputs. GPU consumes inputs through optional head_sink
      // (indices 0-11), with unsupported optional inputs represented by null tensors.
      10u,           // QNN attention_bias <- ONNX attention_bias
      11u,           // QNN head_sink <- ONNX head_sink (GPU only)
      std::nullopt,  // QNN q_norm_weight: unsupported
      std::nullopt   // QNN k_norm_weight: unsupported
#endif
  };

  constexpr size_t kQnnTotalSeqLenIdx = 2;  // index of total_sequence_length in qnn_idx_to_onnx
#ifdef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
  const size_t qnn_input_count =
      qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP ? std::size(qnn_idx_to_onnx) : 12u;
#else
  const size_t qnn_input_count = 10u;
#endif

  for (size_t qnn_idx = 0; qnn_idx < qnn_input_count; ++qnn_idx) {
    const auto onnx_idx = qnn_idx_to_onnx[qnn_idx];
    if (qnn_model_wrapper.GetModelSettings().enable_htp_persistent_buffer &&
        onnx_idx.has_value() && (*onnx_idx == 3 || *onnx_idx == 4)) {
      const auto& output = node_unit.Outputs()[*onnx_idx - 2];
      const bool has_input = onnx_inputs.size() > *onnx_idx && onnx_inputs[*onnx_idx].Exists();
      const auto& cache = has_input ? onnx_inputs[*onnx_idx] : output;
      TensorInfo tensor_info = {};
      RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(cache, tensor_info));
      RETURN_IF_NOT(!tensor_info.is_initializer, "Persistent GQA cache cannot be an initializer");
      RETURN_IF_NOT(tensor_info.shape.size() == 4, "Persistent GQA cache must have rank 4");
      RETURN_IF_NOT(tensor_info.qnn_data_type == QNN_DATATYPE_FLOAT_16,
                    "Engineering persistent GQA buffers require FP16 cache tensors");
      TensorInfo output_info = {};
      RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(output, output_info));
      RETURN_IF_NOT(tensor_info.shape == output_info.shape && tensor_info.qnn_data_type == output_info.qnn_data_type,
                    "Persistent GQA past and present cache shapes and types must match");
      const std::string tensor_name = has_input ? cache.name : output.name + "_persistent";
      QnnTensorWrapper tensor_wrapper(tensor_name, kPersistentTensorType, tensor_info.qnn_data_type,
                                      std::move(tensor_info.quant_param), std::move(tensor_info.shape));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(tensor_wrapper)),
                    "Failed to add persistent GQA cache tensor");
      input_names.push_back(tensor_name);
    } else if (onnx_idx.has_value() && onnx_inputs.size() > *onnx_idx && onnx_inputs[*onnx_idx].Exists()) {
      const auto& onnx_input = onnx_inputs[*onnx_idx];
      // QNN requires total_sequence_length as a 0D scalar, but ONNX provides it as shape [1].
      // Build the tensor wrapper directly with an empty shape to avoid a Reshape.
      if (qnn_idx == kQnnTotalSeqLenIdx) {
        const std::string& input_name = onnx_input.name;
        if (!qnn_model_wrapper.IsQnnTensorWrapperExist(input_name)) {
          TensorInfo tensor_info = {};
          RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(onnx_input, tensor_info));
          tensor_info.shape = {};  // override to 0D scalar
          QnnTensorWrapper tensor_wrapper;
          RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(tensor_info, input_name, tensor_wrapper));
          RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(tensor_wrapper)), "Failed to add tensor.");
        }
        input_names.push_back(input_name);
      } else {
        RETURN_IF_ERROR(ProcessInput(qnn_model_wrapper, onnx_input, logger, input_names));
      }
    } else {
      std::string null_tensor_name = utils::UniqueNameGenerator().New(node_unit, "_null_tensor");
      input_names.emplace_back(null_tensor_name);
      QnnTensorWrapper null_tensor_wrapper = QnnTensorWrapper::MakeNull(null_tensor_name);
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(null_tensor_wrapper)),
                    ("Failed to add null tensor: " + null_tensor_name).c_str());
    }
  }
  return Ort::Status();
}

Ort::Status GroupQueryAttentionOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                                      const OrtNodeUnit& node_unit,
                                                                      std::vector<std::string>&& input_names,
                                                                      const Ort::Logger& logger,
                                                                      bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  OrtNodeAttrHelper node_helper(node_unit);

  std::vector<std::string> param_names;

  const size_t num_outputs = node_unit.Outputs().size();
  const auto& outputs = node_unit.Outputs();

  // num_heads
  std::optional<int64_t> num_heads = node_helper.GetInt64("num_heads");
  RETURN_IF_NOT(num_heads.has_value(), "required attribute num_heads not provided");
  uint32_t num_heads_u32 = SafeInt<uint32_t>(num_heads.value());
  RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                               node_unit.Index(),
                               node_unit.Name(),
                               num_heads_u32,
                               QNN_OP_GROUP_QUERY_ATTENTION_PARAM_NUM_HEADS,
                               param_names));

  // kv_num_heads
  const std::optional<int64_t> kv_num_heads = node_helper.GetInt64("kv_num_heads");
  RETURN_IF_NOT(kv_num_heads.has_value(), "required attribute kv_num_heads not provided");
  const uint32_t kv_num_heads_u32 = SafeInt<uint32_t>(kv_num_heads.value());
  RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                               node_unit.Index(),
                               node_unit.Name(),
                               kv_num_heads_u32,
                               QNN_OP_GROUP_QUERY_ATTENTION_PARAM_KV_NUM_HEADS,
                               param_names));

  // do_rotary
  const int64_t do_rotary = node_helper.Get("do_rotary", static_cast<int64_t>(0));
  const uint32_t do_rotary_u32 = SafeInt<uint32_t>(do_rotary);
  RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                               node_unit.Index(),
                               node_unit.Name(),
                               do_rotary_u32,
                               QNN_OP_GROUP_QUERY_ATTENTION_PARAM_DO_ROTARY,
                               param_names));

  // scale
  RETURN_IF_NOT(num_outputs > 0 && outputs[0].Exists(), "Required output out[0] not provided");
  TensorInfo output_tensor_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_tensor_info));
  RETURN_IF_NOT(output_tensor_info.shape.size() == 3, "Unexpected rank for output out[0]");
  const size_t head_size = output_tensor_info.shape[2] / num_heads.value();
  RETURN_IF(head_size == 0, "head_size can't be zero!");

  const float scale_default = 1.0f / std::sqrt(static_cast<float>(head_size));
  // ONNX GroupQueryAttention treats scale == 0 as "use the default", i.e. 1/sqrt(head_size).
  // node_helper.Get() only falls back to the default when the attribute is absent, so handle the
  // explicit 0.0 case here as well; otherwise QNN GQA computes QK^T * 0 and the softmax degenerates
  // to a uniform distribution (output becomes the mean of value).
  float scale = node_helper.Get("scale", scale_default);
  if (scale == 0.0f) {
    scale = scale_default;
  }
  RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                               node_unit.Index(),
                               node_unit.Name(),
                               scale,
                               QNN_OP_GROUP_QUERY_ATTENTION_PARAM_SCALE,
                               param_names));

#ifdef QNN_EXTENDED_GROUP_QUERY_ATTENTION_AVAILABLE
  // Explicit defaults match the extended op spec. GPU and HTP both validate support for
  // local-window and sliding-cache configurations.
  const auto backend_type = qnn_model_wrapper.GetQnnBackendType();
  if (IsGpuBackend(backend_type) || backend_type == QnnBackendType::HTP) {
    uint32_t cache_capacity = 0;
    RETURN_IF_ERROR(GetGqaCacheCapacity(qnn_model_wrapper, node_unit, cache_capacity));
    const int32_t sliding_window_cache = node_helper.Get("sliding_window_cache", 0);
    // This path is shared by backend validation and graph construction, so both use full attention
    // for non-evicting windows that cover the entire cache.
    const int32_t local_window_size = NormalizeLocalWindowSize(node_helper.Get("local_window_size", -1),
                                                               sliding_window_cache,
                                                               cache_capacity);
    RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                                 node_unit.Index(),
                                 node_unit.Name(),
                                 local_window_size,
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_LOCAL_WINDOW_SIZE,
                                 param_names));
    const uint32_t sliding_window_cache_u32 = SafeInt<uint32_t>(sliding_window_cache);
    RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper,
                                 node_unit.Index(),
                                 node_unit.Name(),
                                 sliding_window_cache_u32,
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_SLIDING_WINDOW_CACHE,
                                 param_names));
  }
#endif

  std::vector<std::string> output_names;
  for (size_t output_idx = 0; output_idx < num_outputs; ++output_idx) {
    if (outputs[output_idx].Exists()) {
      const std::string& output_name = outputs[output_idx].name;
      output_names.push_back(output_name);

      TensorInfo output_info = {};
      RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[output_idx], output_info));

      const bool persistent_cache = qnn_model_wrapper.GetModelSettings().enable_htp_persistent_buffer &&
                                    (output_idx == 1 || output_idx == 2);
      bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name) && !persistent_cache;
      Qnn_TensorType_t tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;

      QnnTensorWrapper output_tensorwrapper(output_name,
                                            tensor_type,
                                            output_info.qnn_data_type,
                                            std::move(output_info.quant_param),
                                            std::move(output_info.shape));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(output_tensorwrapper)), "Failed to add tensor.");
    } else {
      std::string null_tensor_name = utils::UniqueNameGenerator().New(node_unit, "_null_tensor");
      output_names.emplace_back(null_tensor_name);
      QnnTensorWrapper null_tensor_wrapper = QnnTensorWrapper::MakeNull(null_tensor_name);
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(null_tensor_wrapper)),
                    ("Failed to add null tensor: " + null_tensor_name).c_str());
    }
  }

  const std::string node_name = utils::UniqueNameGenerator().New(node_unit);

  const size_t num_inputs = node_unit.Inputs().size();
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(num_inputs > 5 && inputs[5].Exists(), "Required input tensor seqlens_k not provided");

  TensorInfo seqlens_k_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[5], seqlens_k_info));
  if (seqlens_k_info.shape.size() > 1) {
    // The op def for com.microsoft.GroupQueryAttention requires seqlens_k to have rank 1,
    // but ORT does not enforce it. And the Olive AttentionMaskToSequenceLengths graph
    // surgery generates a seqlens_k with shape [batch_size, 1]. QNN's GQA op def does enforce
    // seqlens_k to have rank 1 and will fail during op validation otherwise. So handle
    // the technically out-of-spec rank > 1 seqlens_k by inserting a reshape to [batch_size].
    uint32_t seqlens_k_total_size = std::accumulate(seqlens_k_info.shape.begin(),
                                                    seqlens_k_info.shape.end(),
                                                    1u,
                                                    std::multiplies<uint32_t>());

    RETURN_IF_NOT(seqlens_k_info.shape[0] == seqlens_k_total_size, "Unexpected shape for seqlens_k");
    const auto& seqlens_k_input_name = input_names[1];
    bool is_seqlens_k_graph_input = qnn_model_wrapper.IsGraphInput(seqlens_k_input_name);
    std::string seqlens_k_reshaped = onnxruntime::qnn::utils::UniqueNameGenerator().New(seqlens_k_input_name, "_reshaped");
    RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(seqlens_k_input_name,
                                                     seqlens_k_reshaped,
                                                     seqlens_k_info.shape,
                                                     {seqlens_k_total_size},
                                                     seqlens_k_info.qnn_data_type,
                                                     seqlens_k_info.quant_param.Copy(),
                                                     do_op_validation,
                                                     is_seqlens_k_graph_input));
    input_names[1] = seqlens_k_reshaped;
  }

  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(node_name,
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_GROUP_QUERY_ATTENTION,
                                                std::move(input_names),
                                                std::move(output_names),
                                                std::move(param_names),
                                                do_op_validation),
                "Failed to add node.");

  return Ort::Status();
}

void CreateGroupQueryAttentionOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<GroupQueryAttentionOpBuilder>());
}
#else
void CreateGroupQueryAttentionOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  ORT_UNUSED_PARAMETER(op_type);
  ORT_UNUSED_PARAMETER(op_registrations);
}
#endif  // QNN_GROUP_QUERY_ATTENTION_AVAILABLE

}  // namespace qnn
}  // namespace onnxruntime
