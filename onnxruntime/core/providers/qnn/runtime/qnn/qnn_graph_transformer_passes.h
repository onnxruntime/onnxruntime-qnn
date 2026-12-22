// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include "QnnGraphTransformerConfig.h"

#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

class QnnGraphTransformerPassesManager {
 public:
  explicit QnnGraphTransformerPassesManager(const std::vector<std::string>& disabled_passes,
                                            bool enable_dump_dlc = false)
      : enable_dump_dlc_(enable_dump_dlc) {
    // ALL takes precedence over individual pass exclusions.
    if (std::find(disabled_passes.begin(), disabled_passes.end(), "ALL") != disabled_passes.end()) {
      return;
    }

    pass_name_ptrs_.reserve(pass_names_.size());
    for (auto& name : pass_names_) {
      if (std::find(disabled_passes.begin(), disabled_passes.end(), name) == disabled_passes.end()) {
        // QNN requires char**; std::string::data() provides writable char* in C++17.
        pass_name_ptrs_.push_back(name.data());
      }
    }
  }

  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(QnnGraphTransformerPassesManager);

  // The returned view remains valid for this manager's lifetime.
  QnnGraphTransformer_PassNames_t GetQnnGraphTransformerDefaultPassNames() {
    return {pass_name_ptrs_.empty() ? nullptr : pass_name_ptrs_.data(), static_cast<int>(pass_name_ptrs_.size())};
  }

  bool IsDumpDlcEnabled() const { return enable_dump_dlc_; }

 private:
  // Mirrors the active PostLayout entries in DefaultPassPipeline.cpp, in pipeline order.
  // Names match the optimizer registry; translation-level passes are not part of this pipeline.
  // Keep the strings unchanged after construction so the QNN pointer view stays valid.
  std::vector<std::string> pass_names_ = {
      // "SquashQuantNodes",
      // "RemoveQuantNodes",
      // "PrepareBiases",  // To-Be-Dsiabled
      // "AddDynamicBias",  // To-Be-Dsiabled
      // "CastFp16ToFp32",  // To-Be-Dsiabled
      "RemoveIdentitySplit",
      "SquashConstantInputInstance1",
      "MatmulAddFusion",
      // "MatmulToFC",  // To-Be-Dsiabled
      "MergeLowLevelOpsToBatchnorm",
      "MergeLowLevelOpsToGroupNorm",
      "MergeLowLevelOpsToL2Norm",
      "FoldMinMaxToReluMinMax",
      "MergeLowLevelOpsToPRelu",
      "MergeLowLevelOpsToResize",
      "MergeLowLevelOpsToDepthToSpace",
      "MergeLowLevelOpsToBatchToSpace",
      "MergeLowLevelOpsToSpaceToBatch",
      "MergeLowLevelOpsToSpaceToDepth",
      "SquashPad",
      // "FoldCasts",  // To-Be-Dsiabled
      "FoldSoftmax",
      "MatchChannelShuffle",
      "MatchGelu",
      "MatchHardSwish",
      "MatchSpaceToDepth",
      "OptimizeDepthToSpace",
      "FoldReshapesInstance1",
      "MatchLayerNorm",
      "MatchRmsnorm",
      "FoldToClip",
      "MatchLogit",
      "AdjustNormOpBuffersInstance1",
      "AdjustNormOpFlattenLastDimsInstance1",
      "MatchTopK",
      "OptimizeGatherND",
      "SquashEltwiseProd",
      "SquashEltwiseDiv",
      "SquashEltwiseSum",
      "SquashEltwiseSub",
      "SquashBatchnormInstance1",
      "SquashBoxDecoder",
      "SquashReshapeInstance1",
      "RemoveCastIdentityInstance1",
      // "ForcePruneCast",  // To-Be-Dsiabled
      "ExpandThresholdedRelu",
      "ExpandReduceL2Op",
      "ExpandElementwiseMean",
      "ExpandInverse",
      "SquashTileUnsqueezeToExpand",
      "ExpandExpandOpToEltwise",
      // "AlignMatmulRanks",  // To-Be-Dsiabled
      "FoldReshapesInstance2",
      "RemoveIdentityPreLT",
      // "TransformLayout",
      // "HoistTranspose",  // To-Be-Dsiabled
      "OptimizeDepthBroadcastElementwise",
      "OptimizeUnmatchedMatMul",
      "OptimizeNonInplaceConcat",
      "OptimizeDepthReduce",
      "FallbackDepthBroadcastEltwiseBin",
      "AdjustNormOpBuffersInstance2",
      "AdjustNormOpFlattenLastDimsInstance2",
      "PermuteAxisToLast",
      "RemoveInverseTransposePair",
      "SinkTransposeBelowReduce",
      "ReduceEltwiseBinTranspose",
      "SquashReshapeInstance2",
      "SquashConstantTranspose",
      "ReplaceTRTWithReshape",
      "FoldReshapesInstance4",
      "RecordLoraTensorTransforms",
      "SinkTransposeBelowSum",
      "SquashMultiplePermute",
      "OptimizeNegation",
      "RemoveNoOps1",
      "FoldConcats",
      "OptimizeTransposes",
      "OptimizeTransposeReshape",
      "SquashBatchnormInstance2",
      "MatchGeluApprox",
      // "ExpandLstmOpStructure",  // To-Be-Dsiabled
      // "UnrollLstm",  // To-Be-Dsiabled
      "FoldReshapesInstance3",
      // "UnrollGruTimeSteps",  // To-Be-Dsiabled
      // "ExpandGruOpStructure",  // To-Be-Dsiabled
      "HandleGatherNegativeIndices",
      "InjectCastForGather",
      "RemoveNoOps2",
      "ExpandSparseOpStructure",
      "ProcessCustomIOQuantInfo",
      "HoistTransposeAboveElementWiseMux",
      "SquashConstantInputInstance2",
      "Replace6dOps",
      "FlattenPReluAlpha",
      "OptimizeDetectionOutput",
      // "ConvertFloatBitwidth",  // To-Be-Dsiabled
      "RemoveCastIdentityInstance2",
  };
  std::vector<char*> pass_name_ptrs_;
  const bool enable_dump_dlc_;
};

}  // namespace qnn
}  // namespace onnxruntime
