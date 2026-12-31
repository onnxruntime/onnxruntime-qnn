// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include <string>
#include <type_traits>
#include <vector>

#include "test/providers/qnn/qnn_test_utils.h"
#include "test/unittest_util/qdq_test_utils.h"

#include "gtest/gtest.h"

namespace onnxruntime {
namespace test {

// ONNX Pad shape inference leaves empty-axes output dimensions symbolic.
// An empty axes/pads pair is a no-op, so declare its known shape for HTP assignment.
static void DeclareEmptyPadAxesOutputShape(ModelTestBuilder& builder, const std::string& name,
                                           const std::vector<int64_t>& shape) {
  auto* value_info = builder.model_.mutable_graph()->add_value_info();
  value_info->set_name(name);
  auto* tensor_type = value_info->mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
  auto* output_shape = tensor_type->mutable_shape();
  for (const int64_t dim : shape) {
    output_shape->add_dim()->set_dim_value(dim);
  }
}

static GetTestModelFn BuildPadAxesTestCase(const TestInputDef<float>& data_def,
                                           const std::vector<int64_t>& pads,
                                           const TestInputDef<int64_t>& axes_def,
                                           const std::string& mode = "constant",
                                           bool has_constant_value = false,
                                           bool empty_axes_slot = false,
                                           bool add_chain = false) {
  return [=](ModelTestBuilder& builder) {
    MakeTestInput(builder, "data", data_def);
    MakeTestInput(builder, "pads", TestInputDef<int64_t>({static_cast<int64_t>(pads.size())}, true, pads));
    std::vector<std::string> input_names{"data", "pads", ""};
    if (has_constant_value) {
      MakeTestInput(builder, "value", TestInputDef<float>({}, true, {1.25f}));
      input_names[2] = "value";
    }
    if (empty_axes_slot) {
      input_names.push_back("");
    } else {
      MakeTestInput(builder, "axes", axes_def);
      input_names.push_back("axes");
    }
    builder.MakeOutput("output");
    builder.AddNode("pad", "Pad", input_names, {add_chain ? "pad_out" : "output"}, "",
                    {test::MakeAttribute("mode", mode)});
    if (pads.empty()) {
      DeclareEmptyPadAxesOutputShape(builder, add_chain ? "pad_out" : "output", data_def.GetShape());
    }
    if (add_chain) {
      builder.AddNode("abs", "Abs", {"pad_out"}, {"output"});
    }
  };
}

static void RunPadAxesTest(const std::vector<int64_t>& shape,
                           const std::vector<int64_t>& pads,
                           const TestInputDef<int64_t>& axes_def,
                           const std::string& mode = "constant",
                           bool has_constant_value = false,
                           ExpectedEPNodeAssignment expected_assignment = ExpectedEPNodeAssignment::All,
                           bool empty_axes_slot = false,
                           const std::string& backend = "cpu") {
  const ProviderOptions options{{"backend_type", backend}, {"offload_graph_io_quantization", "0"}};
  RunQnnModelTest(BuildPadAxesTestCase(TestInputDef<float>(shape, false, -2.0f, 2.0f), pads, axes_def,
                                       mode, has_constant_value, empty_axes_slot),
                  options, 18, EPVerificationParams{expected_assignment, ElementwiseAbsoluteVerifier(1e-5f)});
}

TEST_F(QnnCPUBackendTests, PadAxes_SpatialNegativeAxes) {
  RunPadAxesTest({1, 3, 5, 7}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {-2, -1}));
}

TEST_F(QnnCPUBackendTests, PadAxes_ReorderedAxesWithValue) {
  RunPadAxesTest({2, 3, 4}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {2, 0}), "constant", true);
}

TEST_F(QnnCPUBackendTests, PadAxes_AllAxesReordered) {
  RunPadAxesTest({2, 3, 4}, {1, 2, 0, 2, 1, 1}, TestInputDef<int64_t>({3}, true, {2, 0, 1}));
}

TEST_F(QnnCPUBackendTests, PadAxes_MixedCropping) {
  RunPadAxesTest({2, 4, 5}, {-1, 2, 1, -2}, TestInputDef<int64_t>({2}, true, {-1, 1}));
}

TEST_F(QnnCPUBackendTests, PadAxes_NegativePads) {
  RunPadAxesTest({3, 5}, {-1, -2}, TestInputDef<int64_t>({1}, true, {1}));
}

TEST_F(QnnCPUBackendTests, PadAxes_Reflect) {
  RunPadAxesTest({2, 3, 4}, {1, 2}, TestInputDef<int64_t>({1}, true, {-1}), "reflect");
}

TEST_F(QnnCPUBackendTests, PadAxes_Edge) {
  RunPadAxesTest({2, 3, 4}, {1, 2}, TestInputDef<int64_t>({1}, true, {-1}), "edge");
}

TEST_F(QnnCPUBackendTests, PadAxes_EmptyAxes) {
  RunPadAxesTest({2, 3}, {}, TestInputDef<int64_t>({0}, true, {}));
}

TEST_F(QnnCPUBackendTests, PadAxes_EmptyOptionalSlot) {
  RunPadAxesTest({2, 3}, {0, 1, 0, 2}, TestInputDef<int64_t>(true), "constant", false,
                 ExpectedEPNodeAssignment::All, true);
}

TEST_F(QnnCPUBackendTests, PadAxes_DynamicAxesFallback) {
  RunPadAxesTest({2, 3}, {1, 2}, TestInputDef<int64_t>({1}, false, {1}), "constant", false,
                 ExpectedEPNodeAssignment::None);
}

#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

template <typename QuantType>
static void RunQDQPadAxesTest(const std::vector<int64_t>& shape,
                              const std::vector<int64_t>& pads,
                              const TestInputDef<int64_t>& axes_def,
                              const std::string& mode = "constant",
                              bool add_chain = false,
                              bool has_constant_value = false) {
  const TestInputDef<float> data_def(shape, false, -2.0f, 2.0f);
  const GetTestQDQModelFn<QuantType> qdq_model =
      [=](ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_qparams) {
        MakeTestInput(builder, "data", data_def);
        const auto input_qparams = GetTestInputQuantParams<QuantType>(data_def);
        const std::string data_qdq = AddQDQNodePair<QuantType>(
            builder, "qdq_data", "data", input_qparams.scale, input_qparams.zero_point);
        MakeTestInput(builder, "pads", TestInputDef<int64_t>({static_cast<int64_t>(pads.size())}, true, pads));
        MakeTestInput(builder, "axes", axes_def);
        if (has_constant_value) {
          MakeTestInput(builder, "value", TestInputDef<float>({}, true, {1.25f}));
        }
        builder.AddNode("pad", "Pad", {data_qdq, "pads", has_constant_value ? "value" : "", "axes"}, {"pad_out"}, "",
                        {test::MakeAttribute("mode", mode)});
        if (pads.empty()) {
          DeclareEmptyPadAxesOutputShape(builder, "pad_out", shape);
        }
        if (add_chain) {
          const std::string pad_qdq = AddQDQNodePair<QuantType>(
              builder, "qdq_pad", "pad_out", input_qparams.scale, input_qparams.zero_point);
          builder.AddNode("abs", "Abs", {pad_qdq}, {"abs_out"});
        }
        AddQDQNodePairWithOutputAsGraphOutput<QuantType>(
            builder, "qdq_output", add_chain ? "abs_out" : "pad_out", output_qparams[0].scale,
            output_qparams[0].zero_point);
      };
  ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
  // Standard-domain uint16 QDQ requires opset 21; uint8 tests cover Pad axes at opset 18.
  constexpr int opset = std::is_same_v<QuantType, uint16_t> ? 21 : 18;
  TestQDQModelAccuracy<QuantType>(
      BuildPadAxesTestCase(data_def, pads, axes_def, mode, has_constant_value, false, add_chain), qdq_model, options,
      opset, ExpectedEPNodeAssignment::All, QDQTolerance(), ORT_LOGGING_LEVEL_ERROR, "",
      {{"session.disable_cpu_ep_fallback", "1"}});
}

TEST_F(QnnHTPBackendTests, PadAxes_U8SpatialAxes) {
  RunQDQPadAxesTest<uint8_t>({1, 3, 5, 7}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {-2, -1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U16ReorderedAxes) {
  RunQDQPadAxesTest<uint16_t>({2, 3, 4}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {2, 0}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U16SpatialAxes) {
  RunQDQPadAxesTest<uint16_t>({1, 3, 5, 7}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {-2, -1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U16MixedCropping) {
  RunQDQPadAxesTest<uint16_t>({2, 4, 5}, {-1, 2, 1, -2}, TestInputDef<int64_t>({2}, true, {-1, 1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8NegativePads) {
  RunQDQPadAxesTest<uint8_t>({3, 5}, {-1, -2}, TestInputDef<int64_t>({1}, true, {1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8Edge) {
  RunQDQPadAxesTest<uint8_t>({2, 3, 4}, {1, 2}, TestInputDef<int64_t>({1}, true, {-1}), "edge");
}

TEST_F(QnnHTPBackendTests, PadAxes_U8ZeroPads) {
  RunQDQPadAxesTest<uint8_t>({2, 3}, {0, 0}, TestInputDef<int64_t>({1}, true, {1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8Rank5) {
  RunQDQPadAxesTest<uint8_t>({1, 2, 3, 4, 5}, {1, 2, 3, 1}, TestInputDef<int64_t>({2}, true, {-3, -1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8ReorderedAxesWithValue) {
  RunQDQPadAxesTest<uint8_t>({2, 3, 4}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {2, 0}),
                             "constant", false, true);
}

TEST_F(QnnHTPBackendTests, PadAxes_U8MixedCropping) {
  RunQDQPadAxesTest<uint8_t>({2, 4, 5}, {-1, 2, 1, -2}, TestInputDef<int64_t>({2}, true, {-1, 1}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8Reflect) {
  RunQDQPadAxesTest<uint8_t>({2, 3, 4}, {1, 2}, TestInputDef<int64_t>({1}, true, {-1}), "reflect");
}

TEST_F(QnnHTPBackendTests, PadAxes_U8EmptyAxes) {
  RunQDQPadAxesTest<uint8_t>({2, 3}, {}, TestInputDef<int64_t>({0}, true, {}));
}

TEST_F(QnnHTPBackendTests, PadAxes_U8DownstreamChain) {
  RunQDQPadAxesTest<uint8_t>({1, 3, 5, 7}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {-2, -1}),
                             "constant", true);
}

#endif  // defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__linux__)

#if defined(_M_ARM64) || defined(_M_ARM64EC)

TEST_F(QnnGPUBackendTests, PadAxes_SpatialAxes) {
  RunPadAxesTest({1, 3, 5, 7}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {-2, -1}), "constant", false,
                 ExpectedEPNodeAssignment::All, false, "gpu");
}

TEST_F(QnnGPUBackendTests, PadAxes_ReorderedAxes) {
  RunPadAxesTest({2, 3, 4}, {1, 2, 3, 4}, TestInputDef<int64_t>({2}, true, {2, 0}), "constant", false,
                 ExpectedEPNodeAssignment::All, false, "gpu");
}

#endif  // GPU tests

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
