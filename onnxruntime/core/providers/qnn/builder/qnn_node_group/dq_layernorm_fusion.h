// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnModelWrapper;

/// <summary>
/// Fixes an unsigned/signed 8-bit mismatch between a QDQ LayerNormalization's X input and its
/// static scale (and, when also 8-bit and mismatched, its static bias) so the node can run as a
/// native QNN LayerNorm on HTP.
///
/// QNN's HTP LayerNorm validator does not support mixing an UFIXED_POINT_8 operand with a
/// SFIXED_POINT_8 operand between X and its scale/bias. Standard QDQ quantization tooling
/// commonly produces exactly that mix -- an asymmetric unsigned X (uint8) with a symmetric signed
/// scale (int8) -- which fails QNN validation and falls back to CPU EP for the whole node, even
/// though the underlying math is fully representable in 8 bits.
///
/// This fusion requantizes the mismatched static operand(s) to match X's family via an exact,
/// lossless zero-point shift (+/-128): for a per-tensor 8-bit quantized tensor, flipping between
/// SFIXED_POINT_8 and UFIXED_POINT_8 while shifting the zero-point by the opposite amount preserves
/// the dequantized value exactly (no rounding, no clipping) -- it is a pure bit-pattern relabeling.
/// The actual byte-level conversion lives in utils::FlipFixedPoint8Sign (qnn_utils.h), which is a
/// plain, unit-tested function independent of QnnModelWrapper; this class only adds the
/// LayerNorm-specific matching/validation around it.
///
///   x_q --> [DQ] --> LayerNormalization(x, scale_signed_int8, [bias]) --> [Q] --> y_q
///                                        |          |
///                                        v          v
///                              scale_resigned   bias_resigned (if also 8-bit and mismatched)
///
/// Bias handling in practice: CreateOrValidateOnQnn resigns an 8-bit mismatched bias independently
/// of scale (see TryFusion's scale_needs_resign/bias_needs_resign). However, ORT's QDQ selector
/// (OrtNormalizationNodeGroupSelector::Check in qdq_node_group_selector.cc) only forms a QDQGroup
/// NodeUnit for LayerNormalization when its bias -- if present -- is int32; an 8-bit bias of
/// either sign fails that check regardless of match/mismatch, so the whole node falls through to
/// the default op-builder (as float) before TryFusion ever sees it. The bias-resign branch here is
/// therefore correct but not reachable through the current partitioning pipeline; it exists for
/// forward-compatibility if that selector constraint is ever relaxed, and is unit-tested directly
/// via qnn::utils::FlipFixedPoint8Sign (see qnn_utils_test.cc). The DQLayerNormFusion_*MismatchedBias*
/// tests in dq_layernorm_fusion_test.cc document and verify the actual (fallback) behavior.
///
/// Why a separate IQnnNodeGroup instead of extending LayerNormalizationOpBuilder directly: this
/// fusion must claim the whole QDQ NodeUnit -- including deciding whether to resign the static
/// scale/bias initializers -- before LayerNormalizationOpBuilder::IsOpSupported ever runs. The
/// op-builder operates one NodeUnit at a time and has no hook to rewrite a sibling initializer's
/// bytes ahead of its own IsOpSupported/AddToModelBuilder calls, so the resign decision has to
/// happen earlier, at IQnnNodeGroup fusion-matching time, where the whole QDQ group is visible.
/// If this constraint is ever lifted (e.g. op-builders gain a pre-pass over static inputs), this
/// fusion should fold into LayerNormalizationOpBuilder's input-processing path instead.
/// </summary>
class DQLayerNormFusion : public IQnnNodeGroup {
 public:
  ORT_DISALLOW_COPY_AND_ASSIGNMENT(DQLayerNormFusion);

  // Used as Type().
  static constexpr std::string_view kType = "DQLayerNormFusion";

  Ort::Status IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  Ort::Status AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const override;
  gsl::span<const OrtNodeUnit* const> GetNodeUnits() const override;
  const OrtNodeUnit* GetTargetNodeUnit() const override { return node_unit_; }
  std::string_view Type() const override { return kType; }

  static std::unique_ptr<IQnnNodeGroup> TryFusion(
      QnnModelWrapper& qnn_model_wrapper,
      const OrtNodeUnit& layer_norm_node_unit,
      const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
      const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
      const Ort::Logger& logger);

 private:
  explicit DQLayerNormFusion(const OrtNodeUnit& node_unit);

  Ort::Status CreateOrValidateOnQnn(QnnModelWrapper& qmw, bool validate) const;

  std::vector<const OrtNodeUnit*> node_units_;
  const OrtNodeUnit* node_unit_;
};

}  // namespace qnn
}  // namespace onnxruntime
