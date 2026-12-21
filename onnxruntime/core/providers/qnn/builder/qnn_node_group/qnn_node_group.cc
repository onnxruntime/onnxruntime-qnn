// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gsl/gsl>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/qnn_op_types.h"
#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/cast_lone_q_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/channel_shuffle_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/dq_conv_integer_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/dq_matmul_integer_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/dq_q_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/dql_dq_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/gather_transpose_reshape_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/gelu_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/hardsigmoid_mul_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/l2_norm_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/layer_norm_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/lpbqgemm_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/lpbqmatmul_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/builder/qnn_node_group/reshape_einsum_reshape.h"
#include "core/providers/qnn/builder/qnn_node_group/reshape_gemm_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/reshape_transpose_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/slice_concat_spacetodepth_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/spacetodepth_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/reshape_transpose_rank5.h"
#include "core/providers/qnn/builder/qnn_node_group/reshape_transpose_rank5_to_rank4.h"
#include "core/providers/qnn/builder/qnn_node_group/scale_softmax_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_at_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/sequence_length_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/tanh_gelu_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/transpose_reshape_transpose_fusion.h"
#include "core/providers/qnn/builder/qnn_node_group/udo_fusion.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/op_affinity/qnn_op_affinity_map.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

/// <summary>
/// A IQnnNodeGroup class that wraps a single NodeUnit. Most NodeUnits in the ONNX graph will
/// be wrapped by this class.
/// </summary>
class QnnNodeUnitWrapper : public IQnnNodeGroup {
 public:
  explicit QnnNodeUnitWrapper(const OrtNodeUnit& node_unit) : node_unit_(&node_unit) {}
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(QnnNodeUnitWrapper);

  Ort::Status IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const override {
    const std::string& op_type = node_unit_->OpType();
    const auto* op_builder = qnn::GetOpBuilder(op_type);

    RETURN_IF_NOT(op_builder != nullptr, ("Operators of type `" + op_type +
                                          "` are not supported by QNN EP." + op_type + " node `" +
                                          node_unit_->Name() + "` will not be assigned to QNN EP.")
                                             .c_str());

    // op_affinity gate, generic across all op types (not just GroupQueryAttention): if the config
    // pins this op type to a different backend, decline before reaching the op builder.
    RETURN_IF_ERROR(qmw.GetModelSettings().op_affinity.Evaluate(op_type, qmw.GetQnnBackendType()));

    return op_builder->IsOpSupported(qmw, *node_unit_, logger);
  }

  Ort::Status AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const override {
    const std::string& op_type = node_unit_->OpType();
    const auto* op_builder = qnn::GetOpBuilder(op_type);
    RETURN_IF_NOT(op_builder != nullptr, ("[QNN EP]: Missing OpBuilder for OpType " + op_type).c_str());
    return op_builder->AddToModelBuilder(qmw, *node_unit_, logger, /*do_op_validation*/ false);
  }

  gsl::span<const OrtNodeUnit* const> GetNodeUnits() const override {
    return gsl::span<const OrtNodeUnit* const>{&node_unit_, 1ULL};
  }

  const OrtNodeUnit* GetTargetNodeUnit() const override { return node_unit_; }
  std::string_view Type() const override { return "OrtNodeUnit"; }

 private:
  const OrtNodeUnit* node_unit_;
};

/// <summary>
/// The type of a function that tries to fuse NodeUnits into a IQnnNodeGroup.
/// </summary>
using FusionFunc = std::function<std::unique_ptr<IQnnNodeGroup>(QnnModelWrapper& qnn_model_wrapper,
                                                                const OrtNodeUnit& node_unit,
                                                                const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
                                                                const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
                                                                const Ort::Logger& logger)>;

// Maps a starting operator type to the fusion function.
static std::unordered_map<std::string, std::vector<FusionFunc>> fusions = {
    {kOpDequantizeLinear, {DQQFusion::TryFusion}},
    {kOpDynamicQuantizeLinear, {DqlDqFusion::TryFusion}},
    {kOpMatMulInteger, {DQMatMulIntegerFusion::TryFusion}},
    {kOpConvInteger, {DQConvIntegerFusion::TryFusion}},
    {kOpGather, {GatherTransposeReshapeFusion::TryFusion}},
    {kOpHardSigmoid, {HardSigmoidMulFusion::TryFusion}},
    {kOpMatMul, {LowPowerBlockQuantizedMatMulFusion::TryFusion}},
    {kOpGemm, {LowPowerBlockQuantizedGemmFusion::TryFusion, ReshapeGemmFusionGroup::TryFusion4, ReshapeGemmFusionGroup::TryFusion3, ReshapeGemmFusionGroup::TryFusion2}},
    {kOpMul, {ScaleSoftmaxFusion::TryFusion}},
    {kOpCast, {CastLoneQFusion::TryFusion}},
    {kOpErf, {GeluFusion::TryFusion}},
    {kOpTanh, {TanhGeluFusion::TryFusion}},
    {kOpReduceMean, {LayerNormFusion::TryFusionFull, LayerNormFusion::TryFusionGammaOnly, LayerNormFusion::TryFusionCoreOnly}},
    {kOpReduceL2, {L2NormFusion::TryFusion}},
    {kOpEinsum, {ReshapeEinsumReshapeNodeGroup::TryFusion}},
    {kOpReshape, {SpaceToDepthFusion::TryFusion, ChannelShuffleFusion::TryFusionFromReshape, Rank6ToRank5Fusion::TryFusion, ReshapeTransposeFusion::TryFusion, Rank5ToRank4Fusion::TryFusion}},
    {kOpConcat, {SliceConcatSpaceToDepthFusion::TryFusion}},
    {kOpSequenceConstruct, {SequenceAtFusion::TryFusion, SequenceLengthFusion::TryFusion}},
    {kOpTranspose, {ChannelShuffleFusion::TryFusion, TransposeReshapeTransposeFusion::TryFusion}}};

// Keep UDO packages separate so QDQ targets can retry before native fusion selection.
static std::unordered_map<std::string, std::vector<std::string>> udo_packages;

void registerUDO(const std::string& node_type, const std::string& op_package) {
  // shortcut: registration is process-wide; use session-owned candidates when adding session isolation.
  auto& packages = udo_packages[node_type];
  packages.insert(packages.begin(), op_package);
}

static std::unique_ptr<IQnnNodeGroup> TryUdoCandidate(
    const std::string& package, QnnModelWrapper& qmw, const OrtNodeUnit& target,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& claimed,
    const Ort::Logger& logger, bool fuse_qdq) {
  QnnModelWrapper::FusionValidationGuard validation_guard(qmw);
  auto candidate = UDOQDQFusion::TryFusion(target.OpType(), package, qmw, target,
                                           node_to_node_unit, claimed, logger, fuse_qdq);
  if (!candidate) {
    return nullptr;
  }
  for (const OrtNodeUnit* member : candidate->GetNodeUnits()) {
    if (!qmw.GetModelSettings().op_affinity.Evaluate(member->OpType(), qmw.GetQnnBackendType()).IsOK()) {
      return nullptr;
    }
  }
  validation_guard.Commit();
  return candidate;
}

static std::unique_ptr<IQnnNodeGroup> TryUdoFusions(
    QnnModelWrapper& qmw, const OrtNodeUnit& target,
    std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    std::vector<std::unique_ptr<OrtNodeUnit>>& split_node_units,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& claimed,
    const Ort::Logger& logger) {
  const auto registered = udo_packages.find(target.OpType());
  if (registered == udo_packages.end() ||
      !qmw.GetModelSettings().op_affinity.Evaluate(target.OpType(), qmw.GetQnnBackendType()).IsOK()) {
    return nullptr;
  }

  for (const auto& package : registered->second) {
    if (auto candidate = TryUdoCandidate(package, qmw, target, node_to_node_unit, claimed, logger, true)) {
      return candidate;
    }
    if (target.UnitType() == OrtNodeUnit::Type::SingleNode) {
      if (auto candidate = TryUdoCandidate(package, qmw, target, node_to_node_unit, claimed, logger, false)) {
        return candidate;
      }
      continue;
    }

    auto unfused_target = std::make_unique<OrtNodeUnit>(&target.GetNode(), qmw.GetOrtApi());
    auto candidate = TryUdoCandidate(package, qmw, *unfused_target, node_to_node_unit, claimed, logger, false);
    if (!candidate) {
      continue;
    }

    // Commit the split only after float validation and affinity accept the target.
    for (const OrtNode* node : target.GetAllNodesInGroup()) {
      if (node_to_node_unit.at(node) != &target) {
        continue;  // A DQ node can feed multiple input slots.
      }
      auto unit = node == &target.GetNode() ? std::move(unfused_target)
                                            : std::make_unique<OrtNodeUnit>(node, qmw.GetOrtApi());
      node_to_node_unit[node] = unit.get();
      split_node_units.push_back(std::move(unit));
    }
    return candidate;
  }
  return nullptr;
}
/// <summary>
/// Given a starting NodeUnit, this function tries all possible fusions that start with that NodeUnit.
/// If successful, returns a IQnnNodeGroup object that represents the fusion of various NodeUnits.
/// Currently only handles standalone NodeUnits that are not in a QDQ unit but that can change in the future.
/// </summary>
/// <param name="qnn_model_wrapper">QnnModelWrapper that contains the ONNX GraphViewer. Used for validation.</param>
/// <param name="starting_node_unit">NodeUnit that potentially starts a fusion.</param>
/// <param name="node_to_node_unit">Maps a Node* to a NodeUnit*</param>
/// <param name="node_unit_to_qnn_node_group">Maps a NodeUnit* to a IQnnNodeGroup*</param>
/// <param name="logger"></param>
/// <returns>IQnnNodeGroup representing the fusion or an empty std::unique_ptr</returns>
static std::unique_ptr<IQnnNodeGroup> TryQnnFusions(
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& starting_node_unit,
    std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    std::vector<std::unique_ptr<OrtNodeUnit>>& split_node_units,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
    const Ort::Logger& logger) {
  if (starting_node_unit.UnitType() == OrtNodeUnit::Type::SingleNode) {
    if (auto candidate = TryUdoFusions(qnn_model_wrapper, starting_node_unit, node_to_node_unit,
                                       split_node_units, node_unit_to_qnn_node_group, logger)) {
      return candidate;
    }
  }
  // For now, all fusions involve standalone node units (i.e., no wrapping DQ/Q nodes) except
  // MatMul/Gemm w/ LPBQ encodings, Erf, Tanh, Reshape, Concat, and a few others.
  if (starting_node_unit.UnitType() != OrtNodeUnit::Type::SingleNode &&
      starting_node_unit.OpType() != kOpGather &&
      starting_node_unit.OpType() != kOpMatMul &&
      starting_node_unit.OpType() != kOpGemm &&
      starting_node_unit.OpType() != kOpErf &&
      starting_node_unit.OpType() != kOpTanh &&
      starting_node_unit.OpType() != kOpReshape &&
      starting_node_unit.OpType() != kOpConcat) {
    return nullptr;
  }

  auto iter = fusions.find(starting_node_unit.OpType());
  if (iter != fusions.end()) {
    for (auto& fusion_func : iter->second) {
      QnnModelWrapper::FusionValidationGuard validation_guard(qnn_model_wrapper);
      std::unique_ptr<IQnnNodeGroup> fused_node_group = fusion_func(qnn_model_wrapper, starting_node_unit, node_to_node_unit,
                                                                    node_unit_to_qnn_node_group, logger);
      if (fused_node_group) {
        // Check affinity before committing the fusion's validation wrappers.
        // Preserve existing behavior: affinity rejection falls back to individual
        // NodeUnits without trying smaller fusion candidates.
        const OpAffinityMap& affinity = qnn_model_wrapper.GetModelSettings().op_affinity;
        for (const OrtNodeUnit* member : fused_node_group->GetNodeUnits()) {
          if (!affinity.Evaluate(member->OpType(), qnn_model_wrapper.GetQnnBackendType()).IsOK()) {
            return nullptr;
          }
        }

        validation_guard.Commit();
        return fused_node_group;
      }
    }
  }
  return nullptr;
}

// Traverses the ONNX Graph and groups NodeUnits into IQnnNodeGroup objects. Some IQnnNodeGroup objects
// represent a fusion of various NodeUnits. This function generates a vector of indices that
// represent the topological order of the qnn_node_groups.
static Ort::Status GetQnnNodeGroupsImpl(/*out*/ std::vector<std::unique_ptr<IQnnNodeGroup>>& qnn_node_groups,
                                        /*out*/ std::vector<size_t>& sorted_qnn_node_group_indices,
                                        QnnModelWrapper& qnn_model_wrapper,
                                        std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
                                        const size_t num_node_units,
                                        std::vector<std::unique_ptr<OrtNodeUnit>>& split_node_units,
                                        const Ort::Logger& logger) {
  const OrtGraph& graph = qnn_model_wrapper.GetOrtGraph();
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();

  size_t num_nodes = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNumNodes(&graph, &num_nodes));

  std::vector<const OrtNode*> nodes(num_nodes);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Graph_GetNodes(&graph, nodes.data(), nodes.size()));

  sorted_qnn_node_group_indices.reserve(num_node_units);
  qnn_node_groups.reserve(num_node_units);

  std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*> node_unit_to_qnn_node_group;
  std::unordered_map<const IQnnNodeGroup*, size_t> fused_qnn_node_group_indices;
  std::vector<gsl::not_null<const OrtNodeUnit*>> sorted_node_units;
  sorted_node_units.reserve(num_node_units);

  // Resolve registered QDQ targets before native fusions. Float acceptance replaces
  // the shared node map so capability partitioning and compilation retain DQ/Q.
  for (const OrtNode* node : nodes) {
    const auto found = node_to_node_unit.find(node);
    RETURN_IF(found == node_to_node_unit.end(), "Could not find NodeUnit for Node.");
    const OrtNodeUnit* target = found->second;
    if (target->UnitType() != OrtNodeUnit::Type::QDQGroup || node != &target->GetNode()) {
      continue;
    }
    auto candidate = TryUdoFusions(qnn_model_wrapper, *target, node_to_node_unit, split_node_units,
                                   node_unit_to_qnn_node_group, logger);
    if (!candidate) {
      continue;
    }
    fused_qnn_node_group_indices[candidate.get()] = qnn_node_groups.size();
    for (const OrtNodeUnit* member : candidate->GetNodeUnits()) {
      node_unit_to_qnn_node_group.emplace(member, candidate.get());
    }
    qnn_node_groups.push_back(std::move(candidate));
  }

  // Process just the fusions of NodeUnits first to ensure a correct topological order of all IQnnNodeGroups.
  // This is the same approach taken by ORT utilities for grouping Nodes into NodeUnits.
  for (size_t node_index = 0; node_index < num_nodes; ++node_index) {
    gsl::not_null<const OrtNode*> node = nodes[node_index];

    // Get the NodeUnit associated with the node.
    const auto node_unit_it = node_to_node_unit.find(node);
    RETURN_IF_NOT(node_unit_it != node_to_node_unit.end(), "Could not find NodeUnit for Node.");
    gsl::not_null<const OrtNodeUnit*> node_unit = node_unit_it->second;

    // Skip this node if it is not the NodeUnit's target node to ensure NodeUnits are visited in topological order.
    if (node != &node_unit->GetNode()) {
      continue;
    }

    sorted_node_units.push_back(node_unit);

    if (node_unit_to_qnn_node_group.count(node_unit) != 0) {
      continue;  // Already handled this node unit
    }

    std::unique_ptr<IQnnNodeGroup> fused_node_group = TryQnnFusions(qnn_model_wrapper, *node_unit,
                                                                    node_to_node_unit, split_node_units, node_unit_to_qnn_node_group,
                                                                    logger);

    if (fused_node_group) {
      const size_t index = qnn_node_groups.size();
      fused_qnn_node_group_indices[fused_node_group.get()] = index;

      for (const OrtNodeUnit* fused_node_unit : fused_node_group->GetNodeUnits()) {
        assert(fused_node_unit != nullptr);
        node_unit_to_qnn_node_group.insert({fused_node_unit, fused_node_group.get()});
      }

      qnn_node_groups.push_back(std::move(fused_node_group));
    }
  }

  // Create IQnnNodeGroups for the leftover NodeUnits that were not fused.
  for (gsl::not_null<const OrtNodeUnit*> node_unit : sorted_node_units) {
    const auto it = node_unit_to_qnn_node_group.find(node_unit);

    if (it != node_unit_to_qnn_node_group.end()) {
      // Already added this NodeUnit to a IQnnNodeGroup, so we'll skip it.
      // However, if this NodeUnit is the "target" for the IQnnNodeGroup, then add its index to
      // the sorted list of indices.
      gsl::not_null<const IQnnNodeGroup*> fused_qnn_node_group = it->second;
      if (node_unit == fused_qnn_node_group->GetTargetNodeUnit()) {
        sorted_qnn_node_group_indices.push_back(fused_qnn_node_group_indices[fused_qnn_node_group]);
      }
      continue;
    }

    const size_t index = qnn_node_groups.size();
    auto qnn_node_group = std::make_unique<QnnNodeUnitWrapper>(*node_unit);

    node_unit_to_qnn_node_group.insert({node_unit, qnn_node_group.get()});
    qnn_node_groups.push_back(std::move(qnn_node_group));
    sorted_qnn_node_group_indices.push_back(index);
  }

  assert(qnn_node_groups.size() == sorted_qnn_node_group_indices.size());

  return Ort::Status();
}

Ort::Status GetQnnNodeGroups(/*out*/ std::vector<std::unique_ptr<IQnnNodeGroup>>& qnn_node_groups,
                             QnnModelWrapper& qnn_model_wrapper,
                             std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
                             const size_t num_node_units,
                             std::vector<std::unique_ptr<OrtNodeUnit>>& split_node_units,
                             const Ort::Logger& logger) {
  std::vector<size_t> sorted_qnn_node_group_indices;
  std::vector<std::unique_ptr<IQnnNodeGroup>> qnn_node_groups_holder;
  RETURN_IF_ERROR(GetQnnNodeGroupsImpl(qnn_node_groups_holder, sorted_qnn_node_group_indices, qnn_model_wrapper,
                                       node_to_node_unit, num_node_units, split_node_units, logger));

  // Move IQnnNodeGroups to the output std::vector in sorted (topological) order.
  qnn_node_groups.resize(0);
  qnn_node_groups.reserve(qnn_node_groups_holder.size());
  for (auto index : sorted_qnn_node_group_indices) {
    assert(index < qnn_node_groups_holder.size());
    std::unique_ptr<IQnnNodeGroup> qnn_node_group = std::move(qnn_node_groups_holder[index]);
    qnn_node_groups.push_back(std::move(qnn_node_group));
  }

  assert(qnn_node_groups.size() == sorted_qnn_node_group_indices.size());

  return Ort::Status();
}
}  // namespace qnn
}  // namespace onnxruntime
