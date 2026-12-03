// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT
#if !defined(ORT_MINIMAL_BUILD)

#include <set>
#include "test/providers/qnn/infra/qnn_graph_dump_utils.h"
#include "test/providers/qnn/infra/gelu_test_utils.h"

namespace onnxruntime {
namespace test {

class QnnIntegration_Gelu_TraceTest : public QnnHTPBackendTests {};

TEST_F(QnnIntegration_Gelu_TraceTest, FusedGeluMapsAllFiveSourceOps) {
#if defined(_WIN32) && !defined(_M_ARM64) && !defined(_M_ARM64EC)
  GTEST_SKIP() << "GeluFusion not supported on Windows x86 HTP simulation";
#else
  QnnGraphDumpDirectory directory("qnn_gelu_trace");
  auto options = gelu_test::GeluProviderOptions();
  options["enable_framework_op_trace"] = "1";
  options["framework_op_trace_dir"] = directory.path().string();
  RunQnnModelTest(gelu_test::BuildGeluTraceTestCase(), options, 13,
                  EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(5e-3f)});
  if (::testing::Test::IsSkipped() || ::testing::Test::HasFatalFailure()) return;
  std::vector<nlohmann::json> traces;
  for (const auto& file : std::filesystem::directory_iterator(directory.path())) {
    if (file.path().extension() != ".json" || file.path().stem().string().find("_op_trace") == std::string::npos) continue;
    std::ifstream stream(file.path());
    traces.push_back(nlohmann::json::parse(stream));
  }
  ASSERT_EQ(traces.size(), 1u) << "Expected one framework trace file";
  const auto& trace = traces[0];
  EXPECT_EQ(trace.at("backend_type"), "htp");
  ASSERT_EQ(trace.at("soc_traces").size(), 1u);
  ASSERT_FALSE(trace.at("subgraph_traces").empty());
  size_t fused_gelu = 0;
  for (const auto& subgraph : trace.at("subgraph_traces")) {
    for (const auto& mapping : subgraph.at("op_mappings")) {
      if (mapping.value("dst_qnn_op_type", "") != "Gelu") continue;
      ++fused_gelu;
      EXPECT_EQ(mapping.at("node_group_type"), "GeluFusion");
      std::set<std::string> ops;
      for (const auto& source : mapping.at("sources")) {
        if (source.at("type") == "OP") ops.insert(source.at("name").get<std::string>());
      }
      EXPECT_EQ(ops, (std::set<std::string>{"Mul_half", "Div_sqrt2", "Erf_node", "Add_one", "Mul_out"}));
    }
  }
  EXPECT_EQ(fused_gelu, 1u);
#endif
}

}  // namespace test
}  // namespace onnxruntime
#endif
