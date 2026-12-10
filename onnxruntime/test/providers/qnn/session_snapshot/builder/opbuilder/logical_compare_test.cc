// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS

#include <string>

#include "gtest/gtest.h"
#include "QnnTypes.h"
#include "test/providers/qnn/infra/logical_compare_test_models.h"
#include "test/providers/qnn/infra/specs/builder/opbuilder/logical_compare_specs.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime::test {

TEST(QnnSnapshot_LogicalCompare_SessionTest, EqualToCast4D) {
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  const auto verify = [](const nlohmann::json& json) {
    const auto& graph = json.at("graph");
    const auto& nodes = graph.at("nodes");
    const nlohmann::json* equal = nullptr;
    const nlohmann::json* cast = nullptr;
    for (const auto& node : nodes) {
      if (node.at("type") == "ElementWiseEqual") {
        ASSERT_EQ(equal, nullptr);
        equal = &node;
      } else if (node.at("type") == "Cast") {
        ASSERT_EQ(cast, nullptr);
        cast = &node;
      }
    }
    ASSERT_NE(equal, nullptr);
    ASSERT_NE(cast, nullptr);
    ASSERT_EQ(equal->at("input_names").size(), 2u);
    ASSERT_EQ(equal->at("output_names").size(), 1u);
    ASSERT_EQ(cast->at("input_names").size(), 1u);
    ASSERT_EQ(cast->at("output_names").size(), 1u);
    EXPECT_EQ(equal->at("output_names"), cast->at("input_names"));
    const auto& tensors = graph.at("tensors");
    const auto& boolean = tensors.at(equal->at("output_names")[0].get<std::string>());
    const auto& output = tensors.at(cast->at("output_names")[0].get<std::string>());
    EXPECT_EQ(boolean.at("data_type"), QNN_DATATYPE_BOOL_8);
    EXPECT_EQ(output.at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(boolean.at("dims"), kEqualToCastSpec.shape);
    EXPECT_EQ(output.at("dims"), kEqualToCastSpec.shape);
    for (const auto& name : equal->at("input_names")) {
      const auto& tensor = tensors.at(name.get<std::string>());
      EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UFIXED_POINT_8);
      EXPECT_EQ(tensor.at("dims"), kEqualToCastSpec.shape);
      const auto& quant = tensor.at("quant_params").at("scale_offset");
      EXPECT_FLOAT_EQ(quant.at("scale").get<float>(), kEqualToCastSpec.scale);
      EXPECT_EQ(quant.at("offset"), -static_cast<int32_t>(kEqualToCastSpec.zero_point));
    }
  };
  AssertSessionSnapshotJson(BuildQDQEqualToCastTestCase(), options, kEqualToCastSpec.opset,
                            kEqualToCastSpec.name, "", __FILE__, verify);
}

}  // namespace onnxruntime::test

#endif  // !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS
