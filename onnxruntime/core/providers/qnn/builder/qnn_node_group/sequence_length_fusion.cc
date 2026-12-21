// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include "core/providers/qnn/builder/qnn_op_types.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_length_fusion.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_utils.h"

namespace onnxruntime {
namespace qnn {

// ---------------------------------------------------------------------------
// CreateOrValidateOnQnn – forward declaration and convenience macros
// ---------------------------------------------------------------------------

#define ValidateOnQnn(qmw, sequence, seq_length_unit) \
  CreateOrValidateOnQnn((qmw), (sequence), (seq_length_unit), true)
#define CreateOnQnn(qmw, sequence, seq_length_unit) \
  CreateOrValidateOnQnn((qmw), (sequence), (seq_length_unit), false)

static Ort::Status CreateOrValidateOnQnn(QnnModelWrapper& qmw,
                                         const SequenceState& sequence,
                                         const OrtNodeUnit& seq_length_unit,
                                         bool validate);

// ---------------------------------------------------------------------------
// TryFusion
// ---------------------------------------------------------------------------

std::unique_ptr<IQnnNodeGroup> SequenceLengthFusion::TryFusion(
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& seq_construct_unit,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
    const Ort::Logger& logger) {
  ORT_UNUSED_PARAMETER(logger);

  auto candidate = TryResolveSequenceConstruct(qnn_model_wrapper, seq_construct_unit, kOpSequenceLength,
                                               node_to_node_unit, node_unit_to_qnn_node_group);
  if (!candidate.has_value()) {
    return nullptr;
  }
  const SequenceState& sequence = candidate->sequence;
  const OrtNodeUnit* seq_len_unit_ptr = candidate->terminal_unit;

  // The sequence length must fit the INT32 arithmetic used by QNN.
  const size_t N = sequence.Length();
  if (N == 0 || N > static_cast<size_t>(INT32_MAX)) {
    return nullptr;
  }

  // Step 5: Validate element shapes.
  // The per-element ReduceSum needs identical, fully static, non-scalar shapes with positive
  // dimensions and a UINT32 element count; scalar elements have no axes to reduce over.
  {
    std::vector<uint32_t> elem_shape;
    if (!GetUniformElementShape(qnn_model_wrapper, sequence, /*allow_scalar=*/false, elem_shape)) {
      return nullptr;
    }
  }

  // Step 6: Validate element dtype — only FP32 and FP16 are supported.
  //   - The zero-tensor byte-size calculation assumes 4 bytes (FP32) or 2 bytes (FP16);
  //     other dtypes would produce incorrectly-sized static buffers.
  //   - Quantized types (UINT8, INT8, etc.) encode zero via the zero-point, not as raw
  //     zero bytes; filling with zero bytes would encode a nonzero real value.
  {
    TensorInfo elem_info{};
    auto dtype_s = qnn_model_wrapper.GetTensorInfo(sequence.Element(0), elem_info);
    if (!dtype_s.IsOK() ||
        (elem_info.qnn_data_type != QNN_DATATYPE_FLOAT_32 &&
         elem_info.qnn_data_type != QNN_DATATYPE_FLOAT_16)) {
      return nullptr;
    }
  }

  // Step 7: Validate the complete emitted graph on the target backend.
  auto group = std::make_unique<SequenceLengthFusion>(std::move(candidate->sequence), *seq_len_unit_ptr);
  if (!group->IsSupported(qnn_model_wrapper, logger).IsOK()) {
    return nullptr;
  }
  return group;
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

SequenceLengthFusion::SequenceLengthFusion(SequenceState&& sequence,
                                           const OrtNodeUnit& seq_length_unit)
    : sequence_(std::move(sequence)), node_units_(sequence_.prefix_units), terminal_unit_(&seq_length_unit) {
  node_units_.push_back(terminal_unit_);
}

// ---------------------------------------------------------------------------
// IQnnNodeGroup interface
// ---------------------------------------------------------------------------

gsl::span<const OrtNodeUnit* const> SequenceLengthFusion::GetNodeUnits() const {
  return gsl::span<const OrtNodeUnit* const>(node_units_.data(), node_units_.size());
}

const OrtNodeUnit* SequenceLengthFusion::GetTargetNodeUnit() const {
  // SequenceLength is the convergence point: both element tensors (via SequenceConstruct)
  // and any in-partition producer of the sequence edge arrive here. Using SequenceLength as
  // the target ensures GetQnnNodeGroupsImpl emits the group after all producers are scheduled.
  return terminal_unit_;
}

Ort::Status SequenceLengthFusion::IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  ORT_UNUSED_PARAMETER(logger);
  return ValidateOnQnn(qmw, sequence_, *terminal_unit_);
}

Ort::Status SequenceLengthFusion::AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  ORT_UNUSED_PARAMETER(logger);
  return CreateOnQnn(qmw, sequence_, *terminal_unit_);
}

// ---------------------------------------------------------------------------
// CreateOrValidateOnQnn
//
// Routes every APP_WRITE element tensor to the final output via a per-element
// ReduceSum + scalar EWAdd chain, satisfying HTP's requirement that every
// registered tensor flows unbroken to a graph output:
//
//   ReduceSum(elem_i, all axes, keepdims=true) → sum_kd_i  (NATIVE, {1,...,1})
//     [N ops, one per element]
//   EWAdd(sum_kd_{i-1}, sum_kd_i) → chain_i  (NATIVE, {1,...,1})
//     [N-1 ops; absent when N=1]
//   Reshape(accum, {1})                        → float_sum  (NATIVE, {1})
//   EWMul(float_sum, STATIC_ZERO_SCALAR)       → zero_float (NATIVE, {1}, ≈ 0.0f)
//   Cast(zero_float, float→int32)              → zero_int32 (NATIVE, {1}, = 0)
//   EWAdd(zero_int32, STATIC_N_const)          → length_int32 (NATIVE, {1}, = N)
//   Cast(length_int32, int32→int64)            → length (APP_READ, {1}; graph outputs only)
//
// Intermediates after ReduceSum are all {1,...,1}, so extra memory is O(1) in N.
// Node count is 2N+3 for internal outputs and 2N+4 for graph outputs.
//
// QNN output tensors use shape {1} because HTP rejects rank-0 tensors (error 3110).
// The ONNX graph output remains scalar INT64; its byte count is unchanged (8 bytes).
// ---------------------------------------------------------------------------

static Ort::Status CreateOrValidateOnQnn(QnnModelWrapper& qmw,
                                         const SequenceState& sequence,
                                         const OrtNodeUnit& seq_length_unit,
                                         bool validate) {
  const OrtNodeUnit& seq_construct_unit = sequence.ConstructUnit();
  const size_t N = sequence.Length();
  if (N < 1) {
    return MAKE_EP_FAIL("SequenceLengthFusion: SequenceConstruct has no inputs.");
  }
  if (N > static_cast<size_t>(INT32_MAX)) {
    return MAKE_EP_FAIL("SequenceLengthFusion: sequence length exceeds INT32_MAX.");
  }

  const auto& sl_outputs = seq_length_unit.Outputs();
  if (sl_outputs.empty()) {
    return MAKE_EP_FAIL("SequenceLengthFusion: SequenceLength has no outputs.");
  }
  const OrtNodeUnitIODef& final_output = sl_outputs[0];

  const std::string base = utils::UniqueNameGenerator().New(seq_construct_unit);

  // Validate and emit the same complete lowering with the actual tensor descriptors.
  // Obtain element shape and dtype from the first input.
  // TryFusion Step 5 guarantees all elements share the same static non-scalar shape.
  std::vector<uint32_t> elem_shape;
  if (!qmw.GetOnnxShape(sequence.Element(0).shape, elem_shape)) {
    return MAKE_EP_FAIL("SequenceLengthFusion: cannot get element shape.");
  }
  TensorInfo elem_info{};
  {
    auto s = qmw.GetTensorInfo(sequence.Element(0), elem_info);
    if (!s.IsOK()) return s;
  }

  const uint32_t rank = static_cast<uint32_t>(elem_shape.size());
  const std::vector<uint32_t> keepdims_shape(rank, 1u);  // {1,...,1}, same rank as elem

  // Step 1: Register each actual element tensor for validation and emission.
  // Required so GetGraphInputOutputTensorWrapper finds them in model_tensors_map_
  // and HTP's input-tensor setup does not abort with "zero graph inputs".
  RETURN_IF_ERROR(RegisterSequenceInputs(qmw, sequence, "SequenceLengthFusion: failed to add element tensor."));

  // Step 2: ReduceSum(elem_i, all axes, keepdims=true) → sum_kd_i ({1,...,1}) per element.
  // keepdims=true preserves rank so downstream ops don't need to know the element rank.
  auto emit_reduce_sum = [&](const std::string& input_name,
                             const std::string& output_name) -> Ort::Status {
    if (!qmw.IsQnnTensorWrapperExist(output_name)) {
      QnnTensorWrapper out_tw(output_name, QNN_TENSOR_TYPE_NATIVE,
                              elem_info.qnn_data_type, QnnQuantParamsWrapper(),
                              std::vector<uint32_t>(keepdims_shape));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(out_tw)),
                    "SequenceLengthFusion: failed to add ReduceSum output tensor.");
    }
    std::vector<uint32_t> axes_shape{rank};
    std::vector<uint32_t> axes_val;
    axes_val.reserve(rank);
    for (uint32_t j = 0; j < rank; ++j) axes_val.push_back(j);
    QnnParamWrapper axes_p(seq_construct_unit.Index(), seq_construct_unit.Name(),
                           QNN_OP_REDUCE_SUM_PARAM_AXES,
                           std::move(axes_shape), std::move(axes_val));
    const std::string axes_pname = axes_p.GetParamTensorName();
    RETURN_IF_NOT(qmw.AddParamWrapper(std::move(axes_p)),
                  "SequenceLengthFusion: failed to add ReduceSum axes param.");

    Qnn_Scalar_t kd = QNN_SCALAR_INIT;
    kd.dataType = QNN_DATATYPE_BOOL_8;
    kd.bool8Value = 1;
    QnnParamWrapper kd_p(seq_construct_unit.Index(), seq_construct_unit.Name(),
                         QNN_OP_REDUCE_SUM_PARAM_KEEP_DIMS, kd);
    const std::string kd_pname = kd_p.GetParamTensorName();
    RETURN_IF_NOT(qmw.AddParamWrapper(std::move(kd_p)),
                  "SequenceLengthFusion: failed to add ReduceSum keepdims param.");

    RETURN_IF_NOT(
        qmw.CreateQnnNode(
            utils::UniqueNameGenerator().New(output_name, QNN_OP_REDUCE_SUM),
            QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_REDUCE_SUM,
            {input_name}, {output_name}, {axes_pname, kd_pname}, validate),
        "SequenceLengthFusion: failed to create ReduceSum.");
    return Ort::Status();
  };

  // Emit N ReduceSum ops, one per element.
  std::string accum_name = base + "_sum_kd_0";
  {
    auto s = emit_reduce_sum(sequence.Element(0).name, accum_name);
    if (!s.IsOK()) return s;
  }
  for (size_t i = 1; i < N; ++i) {
    const std::string sum_name = base + "_sum_kd_" + std::to_string(i);
    {
      auto s = emit_reduce_sum(sequence.Element(i).name, sum_name);
      if (!s.IsOK()) return s;
    }
    // Step 3: Accumulate sum_kd_i into the running total via EWAdd.
    const std::string chain_name = base + "_chain_" + std::to_string(i);
    if (!qmw.IsQnnTensorWrapperExist(chain_name)) {
      QnnTensorWrapper chain_tw(chain_name, QNN_TENSOR_TYPE_NATIVE,
                                elem_info.qnn_data_type, QnnQuantParamsWrapper(),
                                std::vector<uint32_t>(keepdims_shape));
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(chain_tw)),
                    "SequenceLengthFusion: failed to add chain tensor.");
    }
    RETURN_IF_NOT(
        qmw.CreateQnnNode(
            utils::UniqueNameGenerator().New(chain_name, QNN_OP_ELEMENT_WISE_ADD),
            QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_ADD,
            {accum_name, sum_name}, {chain_name}, {}, validate),
        "SequenceLengthFusion: failed to create EWAdd chain step.");
    accum_name = chain_name;
  }

  // Step 4: Reshape(accum, {1}).  Collapses {1,...,1} (variable rank) → {1}.
  const std::string float_sum_name = base + "_float_sum";
  {
    if (!qmw.IsQnnTensorWrapperExist(float_sum_name)) {
      QnnTensorWrapper fs_tw(float_sum_name, QNN_TENSOR_TYPE_NATIVE,
                             elem_info.qnn_data_type, QnnQuantParamsWrapper(),
                             std::vector<uint32_t>{1u});
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(fs_tw)),
                    "SequenceLengthFusion: failed to add float_sum tensor.");
    }
    RETURN_IF_NOT(
        qmw.CreateQnnNode(
            utils::UniqueNameGenerator().New(base + "_reshape_sum", QNN_OP_RESHAPE),
            QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_RESHAPE,
            {accum_name}, {float_sum_name}, {}, validate),
        "SequenceLengthFusion: failed to create Reshape.");
  }

  // Step 5: STATIC zero scalar ({1}, same dtype as elements) + EWMul → zero_float.
  // A single shared scalar zero replaces N full-size STATIC zero tensors.
  const std::string zero_scalar_name = base + "_zero_scalar";
  if (!qmw.IsQnnTensorWrapperExist(zero_scalar_name)) {
    const size_t bpe = (elem_info.qnn_data_type == QNN_DATATYPE_FLOAT_16) ? 2u : 4u;
    std::vector<uint8_t> zero_bytes(bpe, 0u);
    QnnTensorWrapper zs_tw(zero_scalar_name, QNN_TENSOR_TYPE_STATIC,
                           elem_info.qnn_data_type, QnnQuantParamsWrapper(),
                           std::vector<uint32_t>{1u}, std::move(zero_bytes));
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(zs_tw)),
                  "SequenceLengthFusion: failed to add zero scalar tensor.");
  }
  const std::string zero_float_name = base + "_zero_float";
  if (!qmw.IsQnnTensorWrapperExist(zero_float_name)) {
    QnnTensorWrapper zf_tw(zero_float_name, QNN_TENSOR_TYPE_NATIVE,
                           elem_info.qnn_data_type, QnnQuantParamsWrapper(),
                           std::vector<uint32_t>{1u});
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(zf_tw)),
                  "SequenceLengthFusion: failed to add zero_float tensor.");
  }
  RETURN_IF_NOT(
      qmw.CreateQnnNode(
          utils::UniqueNameGenerator().New(base + "_zero_mul", QNN_OP_ELEMENT_WISE_MULTIPLY),
          QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_MULTIPLY,
          {float_sum_name, zero_scalar_name}, {zero_float_name}, {}, validate),
      "SequenceLengthFusion: failed to create zero-multiply.");

  // Cast the zero to INT32 for QNN arithmetic.
  const std::string zero_int_name = base + "_zero_int32";
  {
    if (!qmw.IsQnnTensorWrapperExist(zero_int_name)) {
      QnnTensorWrapper zi_tw(zero_int_name, QNN_TENSOR_TYPE_NATIVE,
                             QNN_DATATYPE_INT_32, QnnQuantParamsWrapper(),
                             std::vector<uint32_t>{1u});
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(zi_tw)),
                    "SequenceLengthFusion: failed to add zero_int32 tensor.");
    }
    RETURN_IF_NOT(
        qmw.CreateQnnNode(
            utils::UniqueNameGenerator().New(base + "_cast_int32", QNN_OP_CAST),
            QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_CAST,
            {zero_float_name}, {zero_int_name}, {}, validate),
        "SequenceLengthFusion: failed to create Cast.");
  }

  const std::string const_name = base + "_seq_len_const";
  if (!qmw.IsQnnTensorWrapperExist(const_name)) {
    const int32_t n_val = static_cast<int32_t>(N);
    std::vector<uint8_t> data(sizeof(n_val));
    std::memcpy(data.data(), &n_val, sizeof(n_val));
    QnnTensorWrapper const_tw(const_name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_INT_32,
                              QnnQuantParamsWrapper(), std::vector<uint32_t>{1u}, std::move(data));
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(const_tw)),
                  "SequenceLengthFusion: failed to add N constant tensor.");
  }

  const bool is_graph_output = GetSequenceOutputTensorType(qmw, final_output.name) == QNN_TENSOR_TYPE_APP_READ;
  const std::string length_int_name = is_graph_output ? base + "_length_int32" : final_output.name;
  if (!qmw.IsQnnTensorWrapperExist(length_int_name)) {
    QnnTensorWrapper out_tw(length_int_name, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_INT_32,
                            QnnQuantParamsWrapper(), std::vector<uint32_t>{1u});
    RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(out_tw)),
                  "SequenceLengthFusion: failed to add INT32 length tensor.");
  }
  RETURN_IF_NOT(
      qmw.CreateQnnNode(utils::UniqueNameGenerator().New(seq_length_unit),
                        QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_ADD,
                        {zero_int_name, const_name}, {length_int_name}, {}, validate),
      "SequenceLengthFusion: failed to create EWAdd.");

  // Restore the ONNX INT64 type only at a graph output.
  if (is_graph_output) {
    if (!qmw.IsQnnTensorWrapperExist(final_output.name)) {
      QnnTensorWrapper out_tw(final_output.name, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_INT_64,
                              QnnQuantParamsWrapper(), std::vector<uint32_t>{1u});
      RETURN_IF_NOT(qmw.AddTensorWrapper(std::move(out_tw)),
                    "SequenceLengthFusion: failed to add INT64 graph output tensor.");
    }
    RETURN_IF_NOT(
        qmw.CreateQnnNode(utils::UniqueNameGenerator().New(base + "_cast_output", QNN_OP_CAST),
                          QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_CAST,
                          {length_int_name}, {final_output.name}, {}, validate),
        "SequenceLengthFusion: failed to create graph output Cast.");
  }

  return Ort::Status();
}

}  // namespace qnn
}  // namespace onnxruntime
