// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
//
// Shared base class for component-tier tests that exercise GetQnnNodeGroups / TryQnnFusions.
// Provides the common setup (OrtApi stubs, backend, graph plumbing) and the GroupGraph /
// ExpectFused / ExpectRejectedFusionFallsBack assertion helpers used by multiple test files.

#pragma once

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gtest/gtest.h"

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_node_group/qnn_node_group.h"
#include "test/providers/qnn/infra/qnn_fake_ort_graph.h"
#include "test/providers/qnn/infra/qnn_unit_test_utils.h"

namespace onnxruntime {
namespace test {

// Base fixture for tests that call GetQnnNodeGroups on a fake graph and inspect the resulting
// IQnnNodeGroup list. Derived fixtures own their FakeGraph and FakeValueInfo members; this class
// owns the OrtApi stubs, backend manager, wrapper, and node-unit bookkeeping.
class QnnNodeGroupTestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    InstallFakeGraphApiStubs(ctx_.stub_ort_api);
    api_guard_ = std::make_unique<OrtGlobalApiOverride>(&ctx_.stub_ort_api);
    backend_ = std::make_unique<StubBackendManager>(ctx_.MakeApiPtrs(), logger_);
  }

  // Groups `graph` through GetQnnNodeGroups after stamping `activations` with `elem_type`
  // and setting the HTP arch. Stores the result in `groups_`.
  void GroupGraph(const FakeGraph& graph, const std::vector<FakeValueInfo*>& activations,
                  ONNXTensorElementDataType elem_type, QnnHtpDevice_Arch_t htp_arch) {
    for (FakeValueInfo* vi : activations) {
      vi->elem_type = elem_type;
    }
    backend_->HtpArch() = htp_arch;

    for (const auto& node : graph.nodes) {
      node_units_.push_back(std::make_unique<OrtNodeUnit>(node.AsNode(), ctx_.stub_ort_api));
      node_unit_map_.emplace(node.AsNode(), node_units_.back().get());
    }
    wrapper_ = std::make_unique<qnn::QnnModelWrapper>(*graph.AsGraph(), ctx_.MakeApiPtrs(), logger_,
                                                      *backend_->Get(), inputs_, outputs_, settings_);
    const Ort::Status status = qnn::GetQnnNodeGroups(groups_, *wrapper_, node_unit_map_, node_units_.size(), logger_);
    ASSERT_TRUE(status.IsOK()) << status.GetErrorMessage();
  }

  // Asserts that the graph was collapsed into a single group of the given type containing all
  // node units.
  void ExpectFused(const char* fusion_type) {
    ASSERT_EQ(groups_.size(), 1u);
    EXPECT_EQ(groups_[0]->Type(), fusion_type);
    EXPECT_EQ(groups_[0]->GetNodeUnits().size(), node_units_.size());
  }

  // Asserts that a fusion was attempted (`fusion_validate_count` backend validations fired) but
  // rejected — each node unit fell back to its own OrtNodeUnit group, and every fallback group
  // fails IsSupported with the "HTP v68" error.
  void ExpectRejectedFusionFallsBack(int& fusion_validate_calls, int fusion_validate_count,
                                     const char* rejection_substring = "HTP v68") {
    EXPECT_EQ(fusion_validate_calls, fusion_validate_count);

    ASSERT_EQ(groups_.size(), node_units_.size());
    for (size_t i = 0; i < groups_.size(); ++i) {
      EXPECT_EQ(groups_[i]->Type(), "OrtNodeUnit");
      EXPECT_EQ(groups_[i]->GetTargetNodeUnit(), node_units_[i].get());
    }
    EXPECT_TRUE(wrapper_->GetModelTensorsMap().empty());

    for (const auto& group : groups_) {
      const Ort::Status status = group->IsSupported(*wrapper_, logger_);
      ASSERT_FALSE(status.IsOK()) << group->GetTargetNodeUnit()->Name();
      EXPECT_NE(status.GetErrorMessage().find(rejection_substring), std::string::npos)
          << status.GetErrorMessage();
    }
    EXPECT_EQ(fusion_validate_calls, fusion_validate_count)
        << "An op builder ran; the v68 gate must reject before dispatch.";
  }

  // These dependencies outlive graph and model objects owned by derived fixtures.
  OrtApiStubContext ctx_;
  std::unique_ptr<OrtGlobalApiOverride> api_guard_;
  Ort::Logger logger_{MakeNullLogger()};
  std::unique_ptr<StubBackendManager> backend_;

  std::vector<std::unique_ptr<OrtNodeUnit>> node_units_;
  std::unordered_map<const OrtNode*, const OrtNodeUnit*> node_unit_map_;
  qnn::GraphInputOutputInfo inputs_;
  qnn::GraphInputOutputInfo outputs_;
  qnn::ModelSettings settings_;
  std::unique_ptr<qnn::QnnModelWrapper> wrapper_;
  std::vector<std::unique_ptr<qnn::IQnnNodeGroup>> groups_;
};

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
