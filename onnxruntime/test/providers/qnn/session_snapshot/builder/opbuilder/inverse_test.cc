// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD) && QNN_EP_INTERNAL_SYMBOL_ACCESS && \
    (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__))

#include "gtest/gtest.h"
#include "test/providers/qnn/infra/inverse_graph_test_utils.h"
#include "test/providers/qnn/infra/inverse_test_utils.h"
#include "test/providers/qnn/session_snapshot/session_snapshot.h"

namespace onnxruntime {
namespace test {

class QnnSnapshot_Inverse_SessionTest : public QnnHTPBackendTests,
                                        public ::testing::WithParamInterface<InverseSpec> {};

TEST_P(QnnSnapshot_Inverse_SessionTest, Case) {
  const auto& spec = GetParam();
  const auto input = MakeInverseInput(spec);
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // This session path actually compiles; retain the corresponding legacy
  // QDQ default gate. Direct op-builder Snapshots have no numerical gate.
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", uint8_t);
  std::vector<QuantParams<uint8_t>> output_params;
  ASSERT_NO_FATAL_FAILURE(GetInverseOutputQuantParams(input, output_params));
  ASSERT_EQ(output_params.size(), 1u);
  const auto input_params = GetTestInputQuantParams<uint8_t>(input);
  RecordProperty("input_data", nlohmann::json(input.GetRawData()).dump());
  RecordProperty("input_scale", nlohmann::json(input_params.scale).dump());
  RecordProperty("input_zero_point", std::to_string(input_params.zero_point));
  RecordProperty("output_scale", nlohmann::json(output_params[0].scale).dump());
  RecordProperty("output_zero_point", std::to_string(output_params[0].zero_point));
  auto qdq = BuildQDQInverseTestCase<uint8_t>({input}, {}, true);
  GetTestModelFn build = [qdq, output_params](ModelTestBuilder& builder) mutable { qdq(builder, output_params); };
#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  options["num_graph_prepare_threads"] = "1";
#endif
  auto check = [shape = spec.shape, input_params, output_params](const nlohmann::json& graph) {
    ASSERT_NO_FATAL_FAILURE(AssertInverseGraph(graph, shape));
    // Inverse receives FLOAT tensors, not a quantized Inverse NodeUnit.
    // Each quantized boundary must retain its CPU-derived scale and offset.
    const auto& nodes = graph.at("graph").at("nodes");
    const auto& tensors = graph.at("graph").at("tensors");
    EXPECT_EQ(tensors.at("X").at("type"), QNN_TENSOR_TYPE_APP_WRITE);
    EXPECT_EQ(tensors.at("X").at("data_type"), QNN_DATATYPE_FLOAT_32);
    EXPECT_EQ(tensors.at("X").at("dims"), nlohmann::json(shape));
    std::map<std::string, const nlohmann::json*> producers;
    size_t dequantizers = 0;
    for (const auto& node : nodes) {
      if (node.at("type") == QNN_OP_DEQUANTIZE) ++dequantizers;
      for (const auto& name : node.at("output_names")) producers[name.get<std::string>()] = &node;
    }
    auto source = [&](std::string name) {
      for (size_t i = 0; i < nodes.size(); ++i) {
        const auto p = producers.find(name);
        if (p == producers.end() || p->second->at("type") != QNN_OP_CONVERT) break;
        name = p->second->at("input_names").at(0).get<std::string>();
      }
      return name;
    };
    size_t input_boundaries = 0;
    size_t output_boundaries = 0;
    for (const auto& node : nodes) {
      if (node.at("type") != QNN_OP_QUANTIZE) continue;
      ASSERT_EQ(node.at("input_names").size(), 1u);
      ASSERT_EQ(node.at("output_names").size(), 1u);
      const auto input_name = source(node.at("input_names").at(0).get<std::string>());
      const bool at_input = input_name == "X";
      if (at_input) {
        ++input_boundaries;
      } else {
        ++output_boundaries;
        ASSERT_NE(producers.find(input_name), producers.end());
        EXPECT_EQ(producers.at(input_name)->at("type"), QNN_OP_RESHAPE);
        const auto& reshape = *producers.at(input_name);
        ASSERT_EQ(reshape.at("input_names").size(), 1u);
        const auto division = source(reshape.at("input_names").at(0).get<std::string>());
        ASSERT_NE(producers.find(division), producers.end());
        EXPECT_EQ(producers.at(division)->at("type"), QNN_OP_ELEMENT_WISE_DIVIDE);
      }
      const auto& expected = at_input ? input_params : output_params[0];
      const auto quantized_name = node.at("output_names").at(0).get<std::string>();
      const auto& tensor = tensors.at(quantized_name);
      EXPECT_EQ(tensor.at("data_type"), QNN_DATATYPE_UFIXED_POINT_8);
      EXPECT_EQ(tensor.at("dims"), nlohmann::json(shape));
      const auto& params = tensor.at("quant_params");
      EXPECT_EQ(params.at("definition"), QNN_DEFINITION_DEFINED);
      ASSERT_EQ(params.at("encoding"), QNN_QUANTIZATION_ENCODING_SCALE_OFFSET);
      EXPECT_EQ(params.at("scale_offset").at("scale"), nlohmann::json(expected.scale));
      EXPECT_EQ(params.at("scale_offset").at("offset"), -static_cast<int32_t>(expected.zero_point));
      size_t paired = 0;
      for (const auto& dq : nodes) {
        if (dq.at("type") == QNN_OP_DEQUANTIZE &&
            dq.at("input_names") == nlohmann::json::array({quantized_name})) {
          ++paired;
          ASSERT_EQ(dq.at("output_names").size(), 1u);
          const auto float_name = dq.at("output_names").at(0).get<std::string>();
          EXPECT_EQ(tensors.at(float_name).at("dims"), nlohmann::json(shape));
          const auto dtype = tensors.at(float_name).at("data_type").get<uint32_t>();
          EXPECT_TRUE(dtype == QNN_DATATYPE_FLOAT_32 || dtype == QNN_DATATYPE_BFLOAT_16);
          EXPECT_EQ(tensors.at(float_name).at("quant_params").at("definition"), QNN_DEFINITION_UNDEFINED);
          size_t connected = 0;
          if (at_input) {
            for (const auto& reshape : nodes) {
              if (reshape.at("type") == QNN_OP_RESHAPE &&
                  source(reshape.at("input_names").at(0).get<std::string>()) == float_name) ++connected;
            }
          } else {
            for (auto it = tensors.begin(); it != tensors.end(); ++it) {
              if (it.value().at("type") == QNN_TENSOR_TYPE_APP_READ && source(it.key()) == float_name) {
                ++connected;
                EXPECT_EQ(it.value().at("data_type"), QNN_DATATYPE_FLOAT_32);
                EXPECT_EQ(it.value().at("dims"), nlohmann::json(shape));
              }
            }
          }
          EXPECT_EQ(connected, 1u);
        }
      }
      EXPECT_EQ(paired, 1u);
    }
    EXPECT_EQ(input_boundaries, 1u);
    EXPECT_EQ(output_boundaries, 1u);
    EXPECT_EQ(dequantizers, 2u);
  };
  AssertSessionSnapshotJson(build, options, 18, spec.name, "", __FILE__, check);
}

INSTANTIATE_TEST_SUITE_P(
    , QnnSnapshot_Inverse_SessionTest, ::testing::ValuesIn(kInverseQdqSpecs),
    [](const ::testing::TestParamInfo<InverseSpec>& info) { return std::string(info.param.name); });

}  // namespace test
}  // namespace onnxruntime

#endif  // Internal symbols and legacy HTP compile gates
