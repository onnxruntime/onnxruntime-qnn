// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"

#include "test/providers/qnn/session_snapshot/session_snapshot.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_graph_assertions.h"
#include "test/providers/qnn/test_support/builder/opbuilder/reshape/flatten_specs.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Flatten_SessionTest : public ::testing::TestWithParam<FlattenSpec> {};

TEST_P(QnnSnapshot_Flatten_SessionTest, Case) {
  const auto& spec = GetParam();
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "FP16");
  auto build = [&spec](ModelTestBuilder& builder) { BuildFlattenGraphIoModel(builder, spec); };
  auto check_graph = [&spec](const nlohmann::json& graph) {
    AssertFlattenReshapeGraph(graph, "X", "Y", spec.input_shape, spec.output_shape,
                              QNN_DATATYPE_UFIXED_POINT_8);
  };
  AssertSessionSnapshotJson(build, options, 13, spec.name, "session_snapshot/builder/opbuilder/flatten",
                            check_graph);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Flatten_SessionTest, ::testing::ValuesIn(GetFlattenGraphIoSpecs()),
    [](const ::testing::TestParamInfo<FlattenSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // non-minimal internal-symbol build
