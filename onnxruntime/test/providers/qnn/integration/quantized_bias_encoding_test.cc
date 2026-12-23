// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#if !defined(ORT_MINIMAL_BUILD)

#include "test/providers/qnn/qnn_test_utils.h"

namespace onnxruntime {
namespace test {

// Issue #1223: equal per-axis bias scales with per-tensor weights must behave
// like the equivalent scalar bias scale, including the ordinary FC lowering.
TEST_F(QnnHTPBackendTests, GemmPerTensorWeightUniformPerChannelBias) {
  for (bool trans_b : {false, true}) {
    for (bool rank2_bias : {false, true}) {
      SCOPED_TRACE(testing::Message() << "transB=" << trans_b << " rank2_bias=" << rank2_bias);
      GetTestModelFn build = [trans_b, rank2_bias](ModelTestBuilder& builder) {
        const std::vector<uint8_t> input_data{184, 83, 60, 252, 45, 81, 164, 201, 163, 222, 12, 100, 146, 112, 99, 95};
        MakeTestInput<uint8_t>(builder, "x", TestInputDef<uint8_t>({1, 16}, false, input_data));
        builder.AddDequantizeLinearNode<uint8_t>("x_dq", "x", 0.02f, 128, "xf");

        const std::vector<int8_t> weights_nk{
            113, 32, 47, 101, 20, 70, 85, -70, -113, -51, -55, 95, 105, -126, 0, 82,
            -94, 76, -97, -8, 81, -50, -40, -57, 56, -63, 125, -14, -6, 1, 21, 14,
            2, 126, 78, 75, 51, 31, -41, 125, -9, -73, 88, -87, 91, 29, -98, -116,
            -14, -118, -91, 4, 120, -9, 79, 106, 82, 33, -15, 4, -60, -1, -31, -64};
        std::vector<int8_t> weights = weights_nk;
        if (!trans_b) {
          for (size_t n = 0; n < 4; ++n) {
            for (size_t k = 0; k < 16; ++k) weights[k * 4 + n] = weights_nk[n * 16 + k];
          }
        }
        const std::vector<int64_t> weight_shape = trans_b ? std::vector<int64_t>{4, 16} : std::vector<int64_t>{16, 4};
        builder.MakeInitializer<int8_t>("w", weight_shape, weights);
        builder.AddDequantizeLinearNode<int8_t>("w_dq", "w", 0.003f, 0, "wf");
        const std::vector<int64_t> bias_shape = rank2_bias ? std::vector<int64_t>{1, 4} : std::vector<int64_t>{4};
        builder.MakeInitializer<int32_t>("b", bias_shape, {2959, -2930, -2417, -1846});
        builder.Make1DInitializer<float>("sb", std::vector<float>(4, 0.02f * 0.003f));
        builder.Make1DInitializer<int32_t>("zb", std::vector<int32_t>(4, 0));
        builder.AddNode("b_dq", "DequantizeLinear", {"b", "sb", "zb"}, {"bf"}, "",
                        {builder.MakeScalarAttribute("axis", static_cast<int64_t>(rank2_bias ? 1 : 0))});
        builder.AddNode("gemm", "Gemm", {"xf", "wf", "bf"}, {"yf"}, "",
                        {builder.MakeScalarAttribute("transB", static_cast<int64_t>(trans_b))});
        builder.AddQuantizeLinearNode<uint8_t>("y_q", "yf", 0.05f, 128, "y");
        builder.MakeOutput("y");
      };
      ProviderOptions options{{"backend_type", "htp"}, {"offload_graph_io_quantization", "0"}};
      RunQnnModelTest(build, options, 17,
                      EPVerificationParams{ExpectedEPNodeAssignment::All, ElementwiseAbsoluteVerifier(1.0f)});
    }
  }
}

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
